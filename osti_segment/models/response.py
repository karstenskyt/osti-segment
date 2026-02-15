"""API response models — SegmentationResponse schema."""

from typing import Any

from pydantic import BaseModel


class TextLine(BaseModel):
    """A positioned line of text on the page (unclassified)."""

    text: str
    bbox: list[float]  # [x0, y0, x1, y1] page-pixel space


class DrillSegmentation(BaseModel):
    """Segmentation result for a single drill region."""

    drill_index: int
    drill_name: str
    overall_bbox: list[float]  # [x0, y0, x1, y1] page-pixel space
    text_bbox: list[float]
    diagram_bbox: list[float]
    merged_text: str
    diagram_text: str | None = None
    diagram_text_boxes: list[list[float]] | None = None
    text_lines: list[TextLine]


class PageSegmentation(BaseModel):
    """Segmentation result for a single page."""

    page_num: int
    page_size: list[int]  # [width_px, height_px]
    header_bbox: list[float] | None = None  # [x0, y0, x1, y1]
    header_text: str | None = None
    drills: list[DrillSegmentation]


class PageImage(BaseModel):
    """A full-page rendered image."""

    page_num: int
    image_base64: str
    width: int
    height: int


class DrillCropImage(BaseModel):
    """A cropped image of the full drill region (text + diagram)."""

    drill_index: int
    drill_name: str
    image_base64: str
    width: int
    height: int


class DrillDiagramImage(BaseModel):
    """A cropped diagram image for a single drill."""

    drill_index: int
    drill_name: str
    image_base64: str
    width: int
    height: int


class SegmentationResponse(BaseModel):
    """Response from the POST /segment endpoint."""

    version: str = "0.1.0"
    source_filename: str
    render_dpi: int
    pages: list[PageSegmentation]
    page_images: list[PageImage] | None = None
    drill_crop_images: list[DrillCropImage] | None = None
    diagram_images: list[DrillDiagramImage] | None = None
    debug_info: dict[str, Any] | None = None


class HealthResponse(BaseModel):
    """Response from the GET /health endpoint."""

    status: str
    service: str = "osti-segment"
    vlm_available: bool
    vlm_model: str
