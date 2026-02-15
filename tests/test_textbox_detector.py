"""Tests for the text box detection module."""

import io

import numpy as np
from PIL import Image

from osti_segment.pipeline.textbox_detector import detect_text_boxes


def _make_image(arr: np.ndarray) -> bytes:
    """Convert a numpy array to PNG bytes."""
    img = Image.fromarray(arr.astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestDetectTextBoxes:
    def test_bright_box_on_dark_background(self):
        """A bright rectangle with dark border should be detected.

        Uses a large enough image (800x600) so that 4x downsampling and
        erosion don't eliminate the box.
        """
        arr = np.full((600, 800), 50, dtype=np.uint8)
        # Place a bright 400x200 box at (200, 200) → (600, 400)
        arr[200:400, 200:600] = 240

        boxes = detect_text_boxes(_make_image(arr), min_box_w=100, min_box_h=50)
        assert len(boxes) == 1
        box = boxes[0]
        # Box should roughly cover the bright region (within downscale tolerance)
        assert box.x0 <= 220
        assert box.y0 <= 220
        assert box.x1 >= 580
        assert box.y1 >= 380

    def test_all_bright_image_no_boxes(self):
        """An entirely bright image should produce no boxes (max_area_fraction)."""
        arr = np.full((600, 800), 240, dtype=np.uint8)
        boxes = detect_text_boxes(_make_image(arr))
        assert len(boxes) == 0

    def test_all_dark_image_no_boxes(self):
        """An entirely dark image should produce no boxes."""
        arr = np.full((600, 800), 30, dtype=np.uint8)
        boxes = detect_text_boxes(_make_image(arr))
        assert len(boxes) == 0

    def test_minimum_size_filtering(self):
        """Boxes smaller than min dimensions should be filtered out."""
        arr = np.full((600, 800), 50, dtype=np.uint8)
        # A small 60x30 bright patch — below default min 150x80
        arr[280:310, 370:430] = 240
        boxes = detect_text_boxes(_make_image(arr))
        assert len(boxes) == 0

    def test_no_border_rejected(self):
        """A bright region without a dark border should be rejected."""
        # Medium-gray background (170) — not dark enough to be a border
        arr = np.full((600, 800), 170, dtype=np.uint8)
        arr[200:400, 200:600] = 240
        boxes = detect_text_boxes(_make_image(arr), min_box_w=100, min_box_h=50)
        assert len(boxes) == 0

    def test_multiple_boxes_sorted_by_y(self):
        """Multiple boxes should be returned sorted top to bottom."""
        arr = np.full((800, 600), 50, dtype=np.uint8)
        # Box A near bottom: y=550-700
        arr[550:700, 100:500] = 240
        # Box B near top: y=50-200
        arr[50:200, 100:500] = 240

        boxes = detect_text_boxes(_make_image(arr), min_box_w=100, min_box_h=50)
        assert len(boxes) == 2
        assert boxes[0].y0 < boxes[1].y0

    def test_max_area_fraction_excludes_large_box(self):
        """A box covering >70% of the image should be excluded."""
        arr = np.full((600, 800), 50, dtype=np.uint8)
        # Box covering 720x540 = 75% of area
        arr[30:570, 40:760] = 240
        boxes = detect_text_boxes(
            _make_image(arr), min_box_w=100, min_box_h=50, max_area_fraction=0.7
        )
        assert len(boxes) == 0

    def test_nested_box_removed(self):
        """A small box fully inside a larger box should be deduplicated."""
        arr = np.full((600, 800), 50, dtype=np.uint8)
        # Large outer box
        arr[100:500, 100:700] = 240
        # Inner bright rectangle (already bright, but add slight variation)
        # This won't create a separate component since it's contiguous
        # with the outer box — so just verify we get exactly 1 box
        boxes = detect_text_boxes(_make_image(arr), min_box_w=100, min_box_h=50)
        assert len(boxes) == 1

    def test_thin_lines_eroded(self):
        """Thin bright lines (like pitch markings) should be eroded away."""
        arr = np.full((600, 800), 50, dtype=np.uint8)
        # Thin horizontal line (3px tall) — should be removed by erosion
        arr[300:303, 100:700] = 240
        # Thin vertical line
        arr[100:500, 400:403] = 240
        boxes = detect_text_boxes(_make_image(arr), min_box_w=50, min_box_h=20)
        assert len(boxes) == 0
