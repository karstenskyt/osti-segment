"""Pipeline orchestrator — coordinates all segmentation stages."""

import base64
import io
import logging

from PIL import Image

from osti_segment.config import Settings
from osti_segment.models.internal import BoundingBox, DrillExtraction, PageData
from osti_segment.models.response import (
    DrillCropImage,
    DrillDiagramImage,
    DrillSegmentation,
    PageImage,
    PageSegmentation,
    SegmentationResponse,
    TextLine,
)
from osti_segment.vlm.backend import VLMBackend

from ..debug.artifacts import save_debug_artifacts
from .diagram_cropper import crop_diagram
from .pdf_processor import process_pdf
from .segmenter import segment_page
from .text_extractor import extract_drill_text

logger = logging.getLogger(__name__)


def _build_page_segmentation(
    page: PageData,
    extractions: list[DrillExtraction],
) -> PageSegmentation:
    """Build a PageSegmentation from page data and its drill extractions."""
    drills = []
    for ext in extractions:
        text_lines = [
            TextLine(
                text=line.text,
                bbox=[line.x0, line.y0, line.x1, line.y1],
            )
            for line in ext.positioned_lines
        ]
        drills.append(
            DrillSegmentation(
                drill_index=ext.drill_index,
                drill_name=ext.drill_name,
                overall_bbox=ext.overall_bbox,
                text_bbox=ext.text_bbox,
                diagram_bbox=ext.diagram_bbox,
                merged_text=ext.merged_text,
                diagram_text=ext.diagram_text or None,
                diagram_text_boxes=ext.diagram_text_boxes or None,
                text_lines=text_lines,
            )
        )

    header_bbox = None
    if page.header_bbox is not None:
        header_bbox = [
            page.header_bbox.x0, page.header_bbox.y0,
            page.header_bbox.x1, page.header_bbox.y1,
        ]

    return PageSegmentation(
        page_num=page.page_num,
        page_size=[page.page_width_px, page.page_height_px],
        header_bbox=header_bbox,
        header_text=page.header_text,
        drills=drills,
    )


async def run_pipeline(
    pdf_bytes: bytes,
    filename: str,
    vlm: VLMBackend,
    settings: Settings,
    visualization: bool = False,
) -> SegmentationResponse:
    """Run the full segmentation pipeline on a PDF.

    Stages:
    1. PDF Processing — render pages, extract text blocks
    2. Drill Segmentation — VLM identifies drill regions per page
    3. Text Extraction — native text + diagram OCR per drill

    Args:
        pdf_bytes: Raw PDF file bytes.
        filename: Original filename for metadata.
        vlm: VLM backend instance.
        settings: Application settings.
        visualization: If True, include page/drill images in response.

    Returns:
        SegmentationResponse with page segmentations and optional images.
    """
    # Stage 1: PDF Processing
    logger.info(f"Stage 1: Processing PDF '{filename}'")
    pages = process_pdf(pdf_bytes, render_dpi=settings.render_dpi)
    logger.info(f"Stage 1 complete: {len(pages)} pages")

    # Stage 2: Drill Segmentation (sequential per page)
    logger.info("Stage 2: Segmenting pages into drill regions")
    for page in pages:
        regions = await segment_page(
            page, vlm, max_tokens=settings.vlm_max_tokens_segmentation
        )
        page.drill_regions = regions

    total_regions = sum(len(p.drill_regions) for p in pages)
    logger.info(f"Stage 2 complete: {total_regions} drill regions across {len(pages)} pages")

    # Stage 3: Text Extraction (sequential within a page)
    logger.info("Stage 3: Extracting text per drill")
    # Track extractions per page for building page segmentations
    page_extractions: dict[int, list[DrillExtraction]] = {p.page_num: [] for p in pages}
    all_extractions: list[DrillExtraction] = []
    global_idx = 0

    for page in pages:
        for region in page.drill_regions:
            extraction = await extract_drill_text(
                page,
                region,
                global_drill_index=global_idx,
                vlm=vlm,
                max_tokens=settings.vlm_max_tokens_text_extraction,
            )
            page_extractions[page.page_num].append(extraction)
            all_extractions.append(extraction)
            global_idx += 1

    logger.info(f"Stage 3 complete: {len(all_extractions)} drills extracted")

    # Build page segmentations
    page_segmentations = []
    for page in pages:
        page_seg = _build_page_segmentation(page, page_extractions[page.page_num])
        page_segmentations.append(page_seg)

    # Build diagram images
    diagram_images = []
    for ext in all_extractions:
        if ext.diagram_image:
            diagram_images.append(
                DrillDiagramImage(
                    drill_index=ext.drill_index,
                    drill_name=ext.drill_name,
                    image_base64=base64.b64encode(ext.diagram_image).decode("utf-8"),
                    width=ext.diagram_width,
                    height=ext.diagram_height,
                )
            )

    # Build visualization images when enabled
    page_images = None
    drill_crop_images = None
    if visualization:
        page_images = []
        for page in pages:
            img = Image.open(io.BytesIO(page.page_image))
            page_images.append(
                PageImage(
                    page_num=page.page_num,
                    image_base64=base64.b64encode(page.page_image).decode("utf-8"),
                    width=img.width,
                    height=img.height,
                )
            )

        drill_crop_images = []
        for ext in all_extractions:
            if ext.overall_bbox:
                crop_bbox = BoundingBox(
                    x0=ext.overall_bbox[0], y0=ext.overall_bbox[1],
                    x1=ext.overall_bbox[2], y1=ext.overall_bbox[3],
                )
                page = next(
                    (p for p in pages if p.page_num == ext.page_num), None
                )
                if page:
                    crop_bytes, crop_w, crop_h = crop_diagram(
                        page.page_image, crop_bbox
                    )
                    if crop_bytes:
                        drill_crop_images.append(
                            DrillCropImage(
                                drill_index=ext.drill_index,
                                drill_name=ext.drill_name,
                                image_base64=base64.b64encode(crop_bytes).decode("utf-8"),
                                width=crop_w,
                                height=crop_h,
                            )
                        )

    # Build debug info
    debug_info = None
    if settings.debug_mode:
        debug_info = {
            "page_count": len(pages),
            "total_drill_regions": total_regions,
            "total_extractions": len(all_extractions),
            "drills_with_diagrams": len(diagram_images),
            "pages": [
                {
                    "page_num": p.page_num,
                    "width": p.page_width_px,
                    "height": p.page_height_px,
                    "text_blocks": len(p.text_blocks),
                    "drill_regions": len(p.drill_regions),
                }
                for p in pages
            ],
        }

    # Save debug artifacts to disk when enabled
    if settings.debug_mode:
        save_debug_artifacts(settings.debug_output_dir, pages, all_extractions)

    response = SegmentationResponse(
        source_filename=filename,
        render_dpi=settings.render_dpi,
        pages=page_segmentations,
        page_images=page_images,
        drill_crop_images=drill_crop_images,
        diagram_images=diagram_images if diagram_images else None,
        debug_info=debug_info,
    )

    logger.info(
        f"Pipeline complete: {len(all_extractions)} drills, "
        f"{len(diagram_images)} diagram images"
    )
    return response
