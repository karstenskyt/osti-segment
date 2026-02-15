"""Debug artifact saving to output/ directory."""

import io
import logging
from pathlib import Path

from PIL import Image, ImageDraw

from osti_segment.models.internal import DrillExtraction, PageData

logger = logging.getLogger(__name__)


def save_debug_artifacts(
    output_dir: str,
    pages: list[PageData],
    extractions: list[DrillExtraction],
    vlm_logs: dict[str, str] | None = None,
) -> None:
    """Save all debug artifacts to the output directory.

    Args:
        output_dir: Directory path for artifacts.
        pages: All processed pages.
        extractions: All drill extractions.
        vlm_logs: Optional dict of VLM prompt+response logs.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Page images
    for page in pages:
        page_path = out / f"page_{page.page_num:03d}.png"
        page_path.write_bytes(page.page_image)
        logger.debug(f"Saved {page_path}")

        # Segmentation overlay
        if page.drill_regions:
            _save_segmentation_overlay(page, out)

    # Per-drill artifacts
    for ext in extractions:
        prefix = f"drill_{ext.drill_index:03d}"

        # Diagram image
        if ext.diagram_image:
            diagram_path = out / f"{prefix}_diagram.png"
            diagram_path.write_bytes(ext.diagram_image)

        # Text files
        if ext.native_text:
            (out / f"{prefix}_native_text.txt").write_text(
                ext.native_text, encoding="utf-8"
            )
        if ext.diagram_text:
            (out / f"{prefix}_diagram_text.txt").write_text(
                ext.diagram_text, encoding="utf-8"
            )
        if ext.merged_text:
            (out / f"{prefix}_merged_text.txt").write_text(
                ext.merged_text, encoding="utf-8"
            )

    # VLM logs
    if vlm_logs:
        for name, content in vlm_logs.items():
            (out / f"vlm_{name}.txt").write_text(content, encoding="utf-8")

    logger.info(f"Debug artifacts saved to {out}")


def _save_segmentation_overlay(page: PageData, out: Path) -> None:
    """Save a page image with colored drill region overlays."""
    try:
        img = Image.open(io.BytesIO(page.page_image)).convert("RGBA")
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        colors = [
            (255, 0, 0, 60),    # red
            (0, 0, 255, 60),    # blue
            (0, 200, 0, 60),    # green
            (255, 165, 0, 60),  # orange
            (128, 0, 128, 60),  # purple
        ]

        for idx, region in enumerate(page.drill_regions):
            color = colors[idx % len(colors)]
            bb = region.overall_bbox
            draw.rectangle(
                [int(bb.x0), int(bb.y0), int(bb.x1), int(bb.y1)],
                fill=color,
                outline=color[:3] + (200,),
                width=2,
            )

            # Text bbox outline
            tb = region.text_bbox
            draw.rectangle(
                [int(tb.x0), int(tb.y0), int(tb.x1), int(tb.y1)],
                outline=(0, 200, 0, 180),
                width=1,
            )

            # Diagram bbox outline
            db = region.diagram_bbox
            draw.rectangle(
                [int(db.x0), int(db.y0), int(db.x1), int(db.y1)],
                outline=(0, 0, 255, 180),
                width=1,
            )

        result = Image.alpha_composite(img, overlay).convert("RGB")
        seg_path = out / f"page_{page.page_num:03d}_segmented.png"
        result.save(seg_path)
        logger.debug(f"Saved segmentation overlay: {seg_path}")

    except Exception as e:
        logger.warning(f"Failed to save segmentation overlay for page {page.page_num}: {e}")
