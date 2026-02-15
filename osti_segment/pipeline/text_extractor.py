"""Stage 3: Text extraction — native PDF text + VLM diagram OCR + merge."""

import io
import logging

from PIL import Image

from osti_segment.models.internal import (
    BoundingBox,
    DrillExtraction,
    DrillRegion,
    PageData,
    PositionedLine,
)
from osti_segment.vlm.backend import NO_THINK_SUFFIX, VLMBackend, extract_json_from_text
from osti_segment.vlm.prompts import TEXTBOX_OCR_PROMPT, TEXTBOX_OCR_SYSTEM_PROMPT

from .diagram_cropper import crop_diagram
from .textbox_detector import DetectedTextBox, detect_text_boxes

logger = logging.getLogger(__name__)

# qwen3-vl returns empty strings on images larger than ~1500px
_VLM_MAX_IMAGE_DIM = 1024  # px


def _downscale_for_vlm(
    image_data: bytes, max_dim: int = _VLM_MAX_IMAGE_DIM
) -> bytes:
    """Downscale an image so its longest side is at most *max_dim* pixels."""
    img = Image.open(io.BytesIO(image_data))
    if max(img.size) <= max_dim:
        return image_data
    ratio = max_dim / max(img.size)
    new_size = (int(img.width * ratio), int(img.height * ratio))
    img_small = img.resize(new_size, Image.LANCZOS)
    buf = io.BytesIO()
    img_small.save(buf, format="PNG")
    return buf.getvalue()


# Single-letter player markers to filter from diagram text
_PLAYER_MARKERS = {
    "A", "B", "C", "D", "E", "F", "G", "H",
    "GK", "N", "S", "X", "O",
    "A1", "A2", "A3", "A4", "A5",
    "B1", "B2", "B3", "B4", "B5",
    "C1", "C2", "D1", "D2",
    "N1", "N2", "S1", "S2",
}


def _collect_positioned_lines(
    page: PageData, text_bbox: BoundingBox, min_overlap: float = 0.5
) -> list[PositionedLine]:
    """Filter, sort, and merge TextBlocks into positioned lines.

    Union bbox for merged same-line blocks: min(x0), min(y0), max(x1), max(y1).

    Args:
        page: Page data with text blocks.
        text_bbox: Bounding box of the text region.
        min_overlap: Minimum overlap fraction to include a text block.

    Returns:
        List of PositionedLine objects, ordered top-to-bottom.
    """
    _footer_skip = {"created with", "page ", "kwiktactix", "session builder"}

    matching = []
    for block in page.text_blocks:
        block_bbox = BoundingBox(block.x0, block.y0, block.x1, block.y1)
        if block_bbox.overlap_fraction(text_bbox) >= min_overlap:
            text = block.text.strip()
            if len(text) <= 1:
                continue
            if any(text.lower().startswith(s) for s in _footer_skip):
                continue
            matching.append(block)

    matching.sort(key=lambda b: (b.y0, b.x0))

    # Merge blocks on the same line (y-positions within 5px tolerance)
    lines: list[PositionedLine] = []
    prev_y = -999.0
    for block in matching:
        if abs(block.y0 - prev_y) < 5 and lines:
            # Same line — merge text and expand bbox (union)
            prev = lines[-1]
            lines[-1] = PositionedLine(
                text=prev.text + " " + block.text,
                x0=min(prev.x0, block.x0),
                y0=min(prev.y0, block.y0),
                x1=max(prev.x1, block.x1),
                y1=max(prev.y1, block.y1),
                page_num=prev.page_num,
            )
        else:
            lines.append(
                PositionedLine(
                    text=block.text,
                    x0=block.x0,
                    y0=block.y0,
                    x1=block.x1,
                    y1=block.y1,
                    page_num=page.page_num,
                )
            )
        prev_y = block.y0

    return lines


def _join_with_section_breaks(lines: list[PositionedLine]) -> str:
    """Join positioned lines, inserting blank lines at large y-gaps.

    Computes the median inter-line gap and inserts a blank line where
    the gap exceeds 2x the median, preserving section break structure
    from the original PDF layout.
    """
    if not lines:
        return ""
    if len(lines) == 1:
        return lines[0].text

    # Compute inter-line gaps (y0 of next line minus y1 of previous)
    gaps = [lines[i].y0 - lines[i - 1].y1 for i in range(1, len(lines))]
    sorted_gaps = sorted(gaps)
    median_gap = sorted_gaps[len(sorted_gaps) // 2]
    threshold = max(median_gap * 2, 10)  # at least 10px to avoid noise

    parts = [lines[0].text]
    for i in range(1, len(lines)):
        if gaps[i - 1] > threshold:
            parts.append("")  # blank line for section break
        parts.append(lines[i].text)
    return "\n".join(parts)


def collect_native_text(
    page: PageData, text_bbox: BoundingBox, min_overlap: float = 0.5
) -> str:
    """Collect native PDF text blocks within the text bounding box.

    Args:
        page: Page data with text blocks.
        text_bbox: Bounding box of the text region.
        min_overlap: Minimum overlap fraction to include a text block.

    Returns:
        Combined text from matching blocks, ordered top-to-bottom.
        Blank lines are inserted at section breaks detected by y-gaps.
    """
    lines = _collect_positioned_lines(page, text_bbox, min_overlap)
    return _join_with_section_breaks(lines)


def collect_native_text_positioned(
    page: PageData, text_bbox: BoundingBox, min_overlap: float = 0.5
) -> list[PositionedLine]:
    """Collect native PDF text blocks with bounding box coordinates.

    Args:
        page: Page data with text blocks.
        text_bbox: Bounding box of the text region.
        min_overlap: Minimum overlap fraction to include a text block.

    Returns:
        List of PositionedLine objects, ordered top-to-bottom.
    """
    return _collect_positioned_lines(page, text_bbox, min_overlap)


def filter_player_markers(text: str) -> str:
    """Remove standalone player marker lines from extracted text."""
    filtered = []
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.upper() in _PLAYER_MARKERS:
            continue
        filtered.append(line)
    return "\n".join(filtered)


def filter_short_tokens(text: str) -> str:
    """Remove short token lines (position numbers, single chars).

    Real text boxes have multi-word phrases or labels >= 5 chars.
    Lines with < 2 words AND < 5 characters are filtered.
    """
    filtered = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        if len(stripped.split()) < 2 and len(stripped) < 5:
            continue
        filtered.append(line)
    return "\n".join(filtered)


def _crop_text_box(diagram_image: bytes, box: DetectedTextBox) -> bytes:
    """Crop a single detected text box from the diagram image.

    Args:
        diagram_image: Full diagram crop as PNG bytes.
        box: Detected text box coordinates.

    Returns:
        Cropped PNG bytes of just the text box.
    """
    img = Image.open(io.BytesIO(diagram_image))
    cropped = img.crop((box.x0, box.y0, box.x1, box.y1))
    buf = io.BytesIO()
    cropped.save(buf, format="PNG")
    return buf.getvalue()


def merge_texts(native_text: str, diagram_text: str) -> str:
    """Combine native PDF text and diagram-extracted text.

    Native text is returned as-is.  Diagram text is kept in the separate
    ``diagram_text`` field on DrillExtraction so the renderer can display
    it distinctly (e.g. in green).  This function only falls back to
    diagram text when there is no native text at all.
    """
    if native_text.strip():
        return native_text
    return diagram_text


async def extract_drill_text(
    page: PageData,
    region: DrillRegion,
    global_drill_index: int,
    vlm: VLMBackend,
    max_tokens: int = 2048,
) -> DrillExtraction:
    """Extract all text for a single drill region.

    Steps:
    1. Collect native PDF text blocks within the text bbox
    2. Collect positioned lines (always — needed for SegmentationResponse)
    3. Crop the diagram region
    4. Detect text boxes via image processing, then OCR each one
    5. Merge native + diagram text

    Args:
        page: Page data with image and text blocks.
        region: Drill region bounding boxes.
        global_drill_index: Global drill index (0-based).
        vlm: VLM backend for diagram text extraction.
        max_tokens: Max tokens for VLM response.

    Returns:
        DrillExtraction with all text, positioned lines, and cropped diagram.
    """
    # Step 1: Native text — try text_bbox first, fall back to overall_bbox
    native_text = collect_native_text(page, region.text_bbox)
    used_overall_fallback = False
    if len(native_text.strip()) < 20:
        native_text = collect_native_text(page, region.overall_bbox)
        used_overall_fallback = True

    # Step 2: Always collect positioned lines for the response
    effective_bbox = region.overall_bbox if used_overall_fallback else region.text_bbox
    positioned_lines = collect_native_text_positioned(page, effective_bbox)

    # Step 3: Crop diagram
    diagram_image, diagram_w, diagram_h = crop_diagram(
        page.page_image, region.diagram_bbox
    )

    # Step 4: Detect text boxes in diagram crop, then OCR each one
    diagram_text = ""
    diagram_text_boxes_page: list[list[float]] = []

    if diagram_image and diagram_w > 10 and diagram_h > 10:
        text_boxes = detect_text_boxes(diagram_image)
        logger.info(
            f"Drill {global_drill_index}: detected {len(text_boxes)} text box candidates"
        )

        # Filter: exclude boxes that contain native PDF text blocks.
        # A genuine diagram text box is rendered in the image and has no
        # corresponding native text blocks.  Native text panels (like SFA's
        # side panels) contain many text blocks and should be skipped.
        valid_boxes: list[tuple[DetectedTextBox, BoundingBox]] = []
        for tb in text_boxes:
            page_box = BoundingBox(
                region.diagram_bbox.x0 + tb.x0,
                region.diagram_bbox.y0 + tb.y0,
                region.diagram_bbox.x0 + tb.x1,
                region.diagram_bbox.y0 + tb.y1,
            )
            # Count native text blocks whose center falls inside this box
            native_blocks_inside = sum(
                1 for block in page.text_blocks
                if page_box.contains_point(
                    (block.x0 + block.x1) / 2, (block.y0 + block.y1) / 2
                )
            )
            if native_blocks_inside == 0:
                valid_boxes.append((tb, page_box))

        logger.info(
            f"Drill {global_drill_index}: {len(valid_boxes)} text boxes after "
            f"native-text filter (removed {len(text_boxes) - len(valid_boxes)})"
        )

        # OCR each valid text box
        texts: list[str] = []
        for tb, page_box in valid_boxes:
            try:
                crop = _crop_text_box(diagram_image, tb)
                vlm_crop = _downscale_for_vlm(crop)
                response = await vlm.chat_completion(
                    image_data=vlm_crop,
                    system_prompt=TEXTBOX_OCR_SYSTEM_PROMPT,
                    user_prompt=TEXTBOX_OCR_PROMPT,
                    max_tokens=max_tokens,
                    json_mode=False,
                )
                parsed = extract_json_from_text(response.content)

                if parsed is None:
                    response = await vlm.chat_completion(
                        image_data=vlm_crop,
                        system_prompt=TEXTBOX_OCR_SYSTEM_PROMPT + NO_THINK_SUFFIX,
                        user_prompt=TEXTBOX_OCR_PROMPT,
                        max_tokens=max_tokens,
                        json_mode=False,
                    )
                    parsed = extract_json_from_text(response.content)

                if parsed and isinstance(parsed, dict):
                    raw_text = parsed.get("extracted_text", "")
                    filtered = filter_short_tokens(filter_player_markers(raw_text))
                    if filtered.strip():
                        texts.append(filtered)
                        diagram_text_boxes_page.append(
                            [page_box.x0, page_box.y0, page_box.x1, page_box.y1]
                        )
            except Exception as e:
                logger.warning(
                    f"Drill {global_drill_index}: text box OCR failed "
                    f"for box ({tb.x0},{tb.y0},{tb.x1},{tb.y1}): {e}"
                )

        diagram_text = "\n".join(t for t in texts if t.strip())

    # Step 5: Merge
    merged = merge_texts(native_text, diagram_text)

    drill_name = region.drill_name_hint or f"Drill {global_drill_index + 1}"

    return DrillExtraction(
        drill_index=global_drill_index,
        page_num=page.page_num,
        drill_name=drill_name,
        native_text=native_text,
        diagram_text=diagram_text,
        merged_text=merged,
        diagram_image=diagram_image,
        diagram_width=diagram_w,
        diagram_height=diagram_h,
        positioned_lines=positioned_lines,
        overall_bbox=[
            region.overall_bbox.x0, region.overall_bbox.y0,
            region.overall_bbox.x1, region.overall_bbox.y1,
        ],
        text_bbox=[
            region.text_bbox.x0, region.text_bbox.y0,
            region.text_bbox.x1, region.text_bbox.y1,
        ],
        diagram_bbox=[
            region.diagram_bbox.x0, region.diagram_bbox.y0,
            region.diagram_bbox.x1, region.diagram_bbox.y1,
        ],
        diagram_text_boxes=diagram_text_boxes_page,
    )
