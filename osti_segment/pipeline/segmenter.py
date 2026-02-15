"""Stage 2: Drill region segmentation.

Primary: VLM-based segmentation from page image.
Fallback: Image-based segmentation using embedded PDF image positions + text blocks.
"""

import logging
import statistics

from osti_segment.models.internal import BoundingBox, DrillRegion, PageData, TextBlock
from osti_segment.vlm.backend import NO_THINK_SUFFIX, VLMBackend, extract_json_from_text
from osti_segment.vlm.prompts import SEGMENTATION_PROMPT_TEMPLATE, SEGMENTATION_SYSTEM_PROMPT

logger = logging.getLogger(__name__)

# Padding around content-derived bboxes (pixels)
_BBOX_PADDING = 12


def _parse_bbox(data: dict) -> BoundingBox:
    """Parse a bounding box from VLM JSON output."""
    return BoundingBox(
        x0=float(data.get("x0", 0)),
        y0=float(data.get("y0", 0)),
        x1=float(data.get("x1", 0)),
        y1=float(data.get("y1", 0)),
    )


def _detect_header(page: PageData, regions: list[DrillRegion]) -> None:
    """Detect header text blocks above the first drill and set page.header_bbox.

    Header is defined as any text content above the first drill region's
    overall bounding box.
    """
    if not regions:
        return

    pad = _BBOX_PADDING
    w = page.page_width_px
    h = page.page_height_px
    first_drill_y0 = regions[0].overall_bbox.y0

    header_blocks = [
        b for b in page.text_blocks
        if b.y1 < first_drill_y0 and len(b.text.strip()) > 0
    ]
    if header_blocks:
        hx0 = min(b.x0 for b in header_blocks)
        hy0 = min(b.y0 for b in header_blocks)
        hx1 = max(b.x1 for b in header_blocks)
        hy1 = max(b.y1 for b in header_blocks)
        page.header_bbox = BoundingBox(
            max(0, hx0 - pad), max(0, hy0 - pad),
            min(w, hx1 + pad), min(h, hy1 + pad),
        )
        page.header_text = "\n".join(b.text.strip() for b in header_blocks)
        logger.info(
            f"Page {page.page_num}: header detected at "
            f"[{page.header_bbox.x0:.0f}, {page.header_bbox.y0:.0f}, "
            f"{page.header_bbox.x1:.0f}, {page.header_bbox.y1:.0f}]"
        )


# ---------------------------------------------------------------------------
# Image-based fallback segmentation
# ---------------------------------------------------------------------------


def _find_drill_name(blocks: list[TextBlock], region_y0: float,
                     region_y1: float, body_size: float,
                     img_y0: float | None = None) -> str:
    """Find the drill title text within a vertical region.

    Looks for a text block with a larger-than-body font size.
    Prefers titles near the diagram image (within 200px above it)
    over session-level titles at the very top of the page.
    """
    title_threshold = body_size + 0.3 if body_size > 0 else 0
    region_blocks = [
        b for b in blocks
        if b.y0 >= region_y0 - 20 and b.y0 <= region_y1
        and len(b.text.strip()) > 3
        and not b.text.strip().startswith("PAGE ")
        and not b.text.strip().lower().startswith("created with")
    ]
    if not region_blocks:
        return "Unknown Drill"

    # Find all title-sized blocks
    title_blocks = [
        b for b in region_blocks
        if b.font_size > title_threshold
    ]

    if title_blocks and img_y0 is not None and len(title_blocks) > 1:
        # Prefer the title closest to the diagram image (by y distance)
        # over session-level titles at the top of the page
        title_blocks_sorted = sorted(
            title_blocks, key=lambda b: abs(b.y0 - img_y0)
        )
        return title_blocks_sorted[0].text.strip()

    if title_blocks:
        title_blocks.sort(key=lambda b: b.y0)
        return title_blocks[0].text.strip()

    return region_blocks[0].text.strip()


def _get_body_font_size(blocks: list[TextBlock]) -> float:
    """Find the modal (most common) font size -- the body text size."""
    sizes = [round(b.font_size, 1) for b in blocks if b.font_size > 0]
    if not sizes:
        return 0.0
    return statistics.mode(sizes)


def _find_drill_title_blocks(
    blocks: list[TextBlock], body_size: float
) -> list[TextBlock]:
    """Find title-sized text blocks that likely mark drill starts.

    Returns blocks sorted by y position.
    """
    title_threshold = body_size + 0.3 if body_size > 0 else 0
    titles = [
        b for b in blocks
        if b.font_size > title_threshold
        and len(b.text.strip()) > 3
        and not b.text.strip().startswith("PAGE ")
        and not b.text.strip().lower().startswith("created with")
    ]
    titles.sort(key=lambda b: b.y0)
    return titles


def _blocks_in_range(
    blocks: list[TextBlock], y0: float, y1: float
) -> list[TextBlock]:
    """Get text blocks whose vertical center falls within [y0, y1]."""
    return [
        b for b in blocks
        if (b.y0 + b.y1) / 2 >= y0 and (b.y0 + b.y1) / 2 <= y1
    ]


def _content_extent(
    blocks: list[TextBlock], img_bb: BoundingBox | None = None
) -> BoundingBox | None:
    """Compute the tight bounding box around text blocks and optional image.

    Returns None if no content.
    """
    if not blocks and img_bb is None:
        return None

    x0s, y0s, x1s, y1s = [], [], [], []
    for b in blocks:
        x0s.append(b.x0)
        y0s.append(b.y0)
        x1s.append(b.x1)
        y1s.append(b.y1)
    if img_bb is not None:
        x0s.append(img_bb.x0)
        y0s.append(img_bb.y0)
        x1s.append(img_bb.x1)
        y1s.append(img_bb.y1)

    return BoundingBox(min(x0s), min(y0s), max(x1s), max(y1s))


def _image_fallback(page: PageData) -> list[DrillRegion]:
    """Segment a page using embedded image positions + text block analysis.

    Strategy:
    1. Each embedded image corresponds to one drill's diagram.
    2. Drill title blocks (larger font) near each image identify drill starts.
    3. Drill boundaries are placed at the gap between the last text of one
       drill and the title of the next (not at image midpoints).
    4. Text and overall bboxes are computed from actual content extent.
    """
    images = page.image_bboxes
    blocks = page.text_blocks
    w = page.page_width_px
    h = page.page_height_px
    body_size = _get_body_font_size(blocks)

    if not images:
        logger.info(f"Page {page.page_num}: no embedded images, using text-only fallback")
        return _text_only_fallback(page)

    title_blocks = _find_drill_title_blocks(blocks, body_size)
    n = len(images)
    pad = _BBOX_PADDING

    # --- Assign each image to its nearest drill title ---
    image_titles: list[TextBlock | None] = []
    for img_bb in images:
        best = None
        best_dist = float("inf")
        for tb in title_blocks:
            if tb.y0 <= img_bb.y0 + 50:
                dist = abs(tb.y0 - img_bb.y0)
                if dist < best_dist and dist < 500:
                    best = tb
                    best_dist = dist
        image_titles.append(best)

    # --- Compute vertical drill boundaries ---
    drill_y0s: list[float] = []
    drill_y1s: list[float] = []

    for i in range(n):
        title = image_titles[i]
        if title is not None:
            drill_y0s.append(title.y0 - pad)
        elif i == 0:
            first_content_y = images[i].y0
            for b in sorted(blocks, key=lambda x: x.y0):
                if b.y0 < images[i].y0 and b.y0 > 50:
                    first_content_y = b.y0
                    break
            drill_y0s.append(max(0, first_content_y - pad))
        else:
            drill_y0s.append((images[i - 1].y1 + images[i].y0) / 2)

    for i in range(n):
        if i < n - 1:
            next_start = drill_y0s[i + 1]
            drill_blocks = [
                b for b in blocks
                if b.y0 >= drill_y0s[i] and b.y1 <= next_start + pad
            ]
            if drill_blocks:
                last_text_y1 = max(b.y1 for b in drill_blocks)
                drill_y1s.append((last_text_y1 + next_start) / 2)
            else:
                drill_y1s.append(next_start)
        else:
            drill_blocks = [
                b for b in blocks if b.y0 >= drill_y0s[i]
            ]
            if drill_blocks:
                last_y = max(b.y1 for b in drill_blocks)
                drill_y1s.append(min(last_y + pad * 2, h))
            else:
                drill_y1s.append(min(images[i].y1 + pad * 2, h))

    # --- Build regions with content-tight bboxes ---
    regions: list[DrillRegion] = []

    for i, img_bb in enumerate(images):
        drill_y0 = drill_y0s[i]
        drill_y1 = drill_y1s[i]

        diag_bb = BoundingBox(img_bb.x0, img_bb.y0, img_bb.x1, img_bb.y1)

        drill_blocks = _blocks_in_range(blocks, drill_y0, drill_y1)

        if drill_blocks:
            tx0 = min(b.x0 for b in drill_blocks)
            ty0 = min(b.y0 for b in drill_blocks)
            tx1 = max(b.x1 for b in drill_blocks)
            ty1 = max(b.y1 for b in drill_blocks)
            text_bb = BoundingBox(
                max(0, tx0 - pad), max(0, ty0 - pad),
                min(w, tx1 + pad), min(h, ty1 + pad),
            )
        else:
            text_bb = BoundingBox(0, drill_y0, img_bb.x0, drill_y1)

        overall_bb = BoundingBox(
            max(0, min(text_bb.x0, diag_bb.x0) - pad),
            max(0, min(text_bb.y0, diag_bb.y0) - pad),
            min(w, max(text_bb.x1, diag_bb.x1) + pad),
            min(h, max(text_bb.y1, diag_bb.y1) + pad),
        )

        name = _find_drill_name(blocks, drill_y0, drill_y1, body_size, img_bb.y0)

        regions.append(
            DrillRegion(
                drill_index=i,
                overall_bbox=overall_bb,
                text_bbox=text_bb,
                diagram_bbox=diag_bb,
                drill_name_hint=name,
            )
        )

    # Detect header region above first drill
    _detect_header(page, regions)

    logger.info(
        f"Page {page.page_num}: image-based fallback found {len(regions)} drills: "
        f"{[r.drill_name_hint for r in regions]}"
    )
    return regions


def _text_only_fallback(page: PageData) -> list[DrillRegion]:
    """Last resort for pages with no embedded images: single full-page region."""
    w = page.page_width_px
    h = page.page_height_px

    return [
        DrillRegion(
            drill_index=0,
            overall_bbox=BoundingBox(0, 0, w, h),
            text_bbox=BoundingBox(0, 0, w, h),
            diagram_bbox=BoundingBox(0, 0, 0, 0),
            drill_name_hint="Unknown Drill",
        )
    ]


# ---------------------------------------------------------------------------
# VLM segmentation
# ---------------------------------------------------------------------------


async def segment_page(
    page: PageData,
    vlm: VLMBackend,
    max_tokens: int = 4096,
) -> list[DrillRegion]:
    """Identify drill regions on a single page.

    Tries VLM-based segmentation first. Falls back to text-block
    heuristic if VLM fails or returns invalid results.

    Args:
        page: Page data with rendered image and text blocks.
        vlm: VLM backend for image analysis.
        max_tokens: Maximum tokens for VLM response.

    Returns:
        List of DrillRegion for this page.
    """
    prompt = SEGMENTATION_PROMPT_TEMPLATE.format(
        width=page.page_width_px,
        height=page.page_height_px,
    )

    try:
        response = await vlm.chat_completion(
            image_data=page.page_image,
            system_prompt=SEGMENTATION_SYSTEM_PROMPT,
            user_prompt=prompt,
            max_tokens=max_tokens,
            json_mode=True,
        )
        parsed = extract_json_from_text(response.content)

        # Retry with no-think suffix if first attempt fails
        if parsed is None:
            logger.info(f"Page {page.page_num}: retrying segmentation with no-think")
            response = await vlm.chat_completion(
                image_data=page.page_image,
                system_prompt=SEGMENTATION_SYSTEM_PROMPT + NO_THINK_SUFFIX,
                user_prompt=prompt,
                max_tokens=max_tokens,
                json_mode=True,
            )
            parsed = extract_json_from_text(response.content)

        if parsed is None:
            logger.warning(
                f"Page {page.page_num}: VLM segmentation failed, "
                f"using text-block fallback"
            )
            return _image_fallback(page)

        drills_data = parsed.get("drills", [])
        if not drills_data:
            logger.warning(
                f"Page {page.page_num}: VLM returned empty drills, "
                f"using text-block fallback"
            )
            return _image_fallback(page)

        regions: list[DrillRegion] = []
        for idx, drill in enumerate(drills_data):
            name = drill.get("drill_name", "")
            if name == "METADATA":
                continue

            overall = _parse_bbox(drill.get("overall_bbox", {}))
            text = _parse_bbox(drill.get("text_bbox", {}))
            diagram = _parse_bbox(drill.get("diagram_bbox", {}))

            if overall.area <= 0:
                logger.warning(
                    f"Page {page.page_num} drill {idx}: invalid overall bbox, skipping"
                )
                continue

            regions.append(
                DrillRegion(
                    drill_index=idx,
                    overall_bbox=overall,
                    text_bbox=text,
                    diagram_bbox=diagram,
                    drill_name_hint=name,
                )
            )

        if not regions:
            logger.warning(
                f"Page {page.page_num}: no valid drill regions after VLM parsing, "
                f"using text-block fallback"
            )
            return _image_fallback(page)

        # Detect header region above first drill from text blocks
        _detect_header(page, regions)

        logger.info(
            f"Page {page.page_num}: VLM segmented into {len(regions)} drill regions"
        )
        return regions

    except Exception as e:
        logger.error(f"Page {page.page_num}: segmentation error: {e}")
        return _image_fallback(page)
