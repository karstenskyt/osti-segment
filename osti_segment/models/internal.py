"""Internal pipeline data models."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TextBlock:
    """A text block extracted from a PDF page with bounding box."""

    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    page_num: int
    font_size: float = 0.0
    is_bold: bool = False


@dataclass
class BoundingBox:
    """Axis-aligned bounding box in pixel coordinates."""

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def area(self) -> float:
        return max(0, self.width) * max(0, self.height)

    def contains_point(self, x: float, y: float) -> bool:
        """Check if a point is inside this bounding box."""
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1

    def intersection_area(self, other: BoundingBox) -> float:
        """Calculate intersection area with another bounding box."""
        ix0 = max(self.x0, other.x0)
        iy0 = max(self.y0, other.y0)
        ix1 = min(self.x1, other.x1)
        iy1 = min(self.y1, other.y1)
        if ix1 <= ix0 or iy1 <= iy0:
            return 0.0
        return (ix1 - ix0) * (iy1 - iy0)

    def overlap_fraction(self, other: BoundingBox) -> float:
        """Fraction of this box's area that overlaps with another."""
        if self.area == 0:
            return 0.0
        return self.intersection_area(other) / self.area


@dataclass
class DrillRegion:
    """A drill region identified on a page by the VLM segmenter."""

    drill_index: int
    overall_bbox: BoundingBox
    text_bbox: BoundingBox
    diagram_bbox: BoundingBox
    drill_name_hint: str = ""


@dataclass
class PageData:
    """All data extracted from a single PDF page."""

    page_num: int
    page_image: bytes
    page_width_px: int
    page_height_px: int
    pdf_width_pts: float
    pdf_height_pts: float
    text_blocks: list[TextBlock] = field(default_factory=list)
    image_bboxes: list[BoundingBox] = field(default_factory=list)
    drill_regions: list[DrillRegion] = field(default_factory=list)
    header_bbox: BoundingBox | None = None
    header_text: str | None = None


@dataclass
class PositionedLine:
    """A line of text with its bounding box on the page."""

    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    page_num: int


@dataclass
class DrillExtraction:
    """Complete extraction result for a single drill."""

    drill_index: int
    page_num: int
    drill_name: str
    native_text: str
    diagram_text: str
    merged_text: str
    diagram_image: bytes
    diagram_width: int
    diagram_height: int
    positioned_lines: list[PositionedLine] = field(default_factory=list)
    overall_bbox: list[float] = field(default_factory=list)
    text_bbox: list[float] = field(default_factory=list)
    diagram_bbox: list[float] = field(default_factory=list)
    diagram_text_boxes: list[list[float]] = field(default_factory=list)
