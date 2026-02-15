"""Stage 1: PDF processing — page rendering and text block extraction via PyMuPDF."""

import logging

import fitz  # PyMuPDF

from osti_segment.models.internal import BoundingBox, PageData, TextBlock

logger = logging.getLogger(__name__)


_MIN_IMAGE_DIM = 400  # pixels — skip logos, icons, decorations

# Vector bullet detection: filled shapes smaller than this (in PDF points)
_BULLET_MAX_DIM = 8.0  # pts — real bullets are ~2-4pt circles/squares


def _detect_vector_bullets(page: fitz.Page) -> set[float]:
    """Find y-centers (PDF points) of small filled vector shapes that are bullets.

    Many PDFs render bullet points as tiny filled circles or squares via
    drawing commands rather than text glyphs.  PyMuPDF's text extraction
    misses them entirely.  This function collects their vertical positions
    so we can prepend '•' to the matching text spans.
    """
    bullet_y_centers: set[float] = set()
    try:
        drawings = page.get_drawings()
    except Exception:
        return bullet_y_centers

    for path in drawings:
        rect = path.get("rect")
        if rect is None:
            continue
        w = rect[2] - rect[0]
        h = rect[3] - rect[1]
        # Must be small, roughly square, and filled
        if w > _BULLET_MAX_DIM or h > _BULLET_MAX_DIM:
            continue
        if w < 0.5 or h < 0.5:
            continue
        if max(w, h) / min(w, h) > 2.0:
            continue  # not square-ish
        if not path.get("fill"):
            continue  # not filled
        y_center = (rect[1] + rect[3]) / 2.0
        bullet_y_centers.add(y_center)

    return bullet_y_centers


def _detect_symbol_bullets(text_blocks: list[TextBlock], zoom: float) -> set[float]:
    """Find y-centers of single-char text blocks that are symbol-font bullets.

    Some PDFs encode bullet characters in a symbol font — PyMuPDF extracts
    them as U+FFFD (replacement character) or other single non-ASCII
    non-alphanumeric glyphs.  This detects those and returns their
    y-centers (in PDF points) so ``_apply_bullet_prefixes`` can add '•'.
    The matched blocks are removed from *text_blocks* in-place so they
    don't appear as orphan single-char text.
    """
    bullet_y_centers: set[float] = set()
    to_remove: list[int] = []
    for i, tb in enumerate(text_blocks):
        text = tb.text.strip()
        if len(text) == 1 and (
            text == "\ufffd"  # U+FFFD replacement character
            or (ord(text) > 127 and not text.isalpha() and not text.isdigit())
        ):
            y_center = (tb.y0 + tb.y1) / 2.0 / zoom  # back to PDF pts
            bullet_y_centers.add(y_center)
            to_remove.append(i)
    # Remove bullet blocks so they don't appear as orphan text
    for i in reversed(to_remove):
        text_blocks.pop(i)
    return bullet_y_centers


def _apply_bullet_prefixes(
    text_blocks: list[TextBlock],
    bullet_y_centers: set[float],
    zoom: float,
) -> None:
    """Prepend '• ' to text blocks whose y-center aligns with a vector bullet.

    Matching tolerance: half a typical line height (~5 PDF pts).
    """
    if not bullet_y_centers:
        return

    tolerance = 5.0  # PDF points
    for tb in text_blocks:
        # Convert pixel coords back to PDF points for matching
        tb_y_center_pts = ((tb.y0 + tb.y1) / 2.0) / zoom
        for by in bullet_y_centers:
            if abs(tb_y_center_pts - by) < tolerance:
                if not tb.text.startswith("•"):
                    tb.text = "• " + tb.text
                break


def _extract_image_bboxes(page: fitz.Page, zoom: float) -> list[BoundingBox]:
    """Extract bounding boxes of large embedded images on a page.

    Filters out small images (logos, icons) and deduplicates overlapping
    rects from the same visual diagram (PDF layers).
    """
    seen: list[BoundingBox] = []

    for img in page.get_images(full=True):
        xref = img[0]
        for rect in page.get_image_rects(xref):
            bb = BoundingBox(
                x0=rect.x0 * zoom,
                y0=rect.y0 * zoom,
                x1=rect.x1 * zoom,
                y1=rect.y1 * zoom,
            )
            if bb.width < _MIN_IMAGE_DIM or bb.height < _MIN_IMAGE_DIM:
                continue
            # Deduplicate: skip if >80% overlaps an already-seen bbox
            if any(bb.overlap_fraction(s) > 0.8 for s in seen):
                continue
            seen.append(bb)

    # Sort top-to-bottom
    seen.sort(key=lambda b: b.y0)

    # Merge vertically adjacent images that span the same width (e.g. PowerPoint
    # exports split a single pitch background into top/bottom halves).
    page_width = page.rect.width * zoom
    merged: list[BoundingBox] = []
    for bb in seen:
        if (
            merged
            and bb.width > page_width * 0.9
            and merged[-1].width > page_width * 0.9
            and bb.y0 - merged[-1].y1 < 5
        ):
            merged[-1] = BoundingBox(
                min(merged[-1].x0, bb.x0),
                merged[-1].y0,
                max(merged[-1].x1, bb.x1),
                bb.y1,
            )
        else:
            merged.append(bb)

    return merged


def process_pdf(pdf_bytes: bytes, render_dpi: int = 300) -> list[PageData]:
    """Render each page as a high-resolution image and extract text blocks.

    Args:
        pdf_bytes: Raw PDF file bytes.
        render_dpi: DPI for page rendering (default 300).

    Returns:
        List of PageData, one per page.
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        pages: list[PageData] = []

        for page_idx in range(len(doc)):
            page = doc[page_idx]
            page_num = page_idx + 1

            # Render page as PNG at target DPI
            zoom = render_dpi / 72.0
            mat = fitz.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=mat)
            png_bytes = pix.tobytes("png")

            # Extract text blocks with bounding boxes
            raw_blocks = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)
            text_blocks: list[TextBlock] = []

            for block in raw_blocks.get("blocks", []):
                if block.get("type") != 0:  # text blocks only
                    continue
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        text = span.get("text", "").strip()
                        if not text:
                            continue
                        bbox = span.get("bbox", (0, 0, 0, 0))
                        font_size = span.get("size", 0.0)
                        flags = span.get("flags", 0)
                        is_bold = bool(flags & 2**4)  # bit 4 = bold

                        # Scale PDF coordinates to pixel coordinates
                        text_blocks.append(
                            TextBlock(
                                text=text,
                                x0=bbox[0] * zoom,
                                y0=bbox[1] * zoom,
                                x1=bbox[2] * zoom,
                                y1=bbox[3] * zoom,
                                page_num=page_num,
                                font_size=font_size,
                                is_bold=is_bold,
                            )
                        )

            # Detect symbol-font bullets (U+FFFD / non-ASCII glyphs)
            sym_bullet_ys = _detect_symbol_bullets(text_blocks, zoom)
            if sym_bullet_ys:
                _apply_bullet_prefixes(text_blocks, sym_bullet_ys, zoom)
                logger.info(
                    f"Page {page_num}: detected {len(sym_bullet_ys)} symbol-font bullets"
                )

            # Detect vector bullet shapes and prepend '•' to matching text
            bullet_ys = _detect_vector_bullets(page)
            if bullet_ys:
                _apply_bullet_prefixes(text_blocks, bullet_ys, zoom)
                logger.info(
                    f"Page {page_num}: detected {len(bullet_ys)} vector bullets"
                )

            # Extract embedded image bounding boxes (scaled to pixels)
            image_bboxes = _extract_image_bboxes(page, zoom)

            page_data = PageData(
                page_num=page_num,
                page_image=png_bytes,
                page_width_px=pix.width,
                page_height_px=pix.height,
                pdf_width_pts=page.rect.width,
                pdf_height_pts=page.rect.height,
                text_blocks=text_blocks,
                image_bboxes=image_bboxes,
            )
            pages.append(page_data)
            logger.info(
                f"Page {page_num}: {pix.width}x{pix.height}px, "
                f"{len(text_blocks)} text blocks, {len(image_bboxes)} images"
            )
    finally:
        doc.close()

    logger.info(f"Processed {len(pages)} pages from PDF")
    return pages
