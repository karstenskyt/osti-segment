"""FastAPI application — PDF segmentation service for soccer coaching PDFs."""

import logging

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from osti_segment.config import Settings, settings
from osti_segment.models.response import HealthResponse, SegmentationResponse
from osti_segment.pipeline.orchestrator import run_pipeline
from osti_segment.vlm.backend import create_vlm_backend

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="OSTI Segment Service",
    description="PDF segmentation and text extraction from soccer coaching PDFs",
    version="0.1.0",
)

# Create VLM backend at startup
_vlm = create_vlm_backend(
    ollama_url=settings.ollama_url,
    vlm_model=settings.vlm_model,
    timeout=settings.vlm_timeout_seconds,
)


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Check service health including VLM availability."""
    vlm_ok = await _vlm.check_health()
    return HealthResponse(
        status="healthy" if vlm_ok else "degraded",
        vlm_available=vlm_ok,
        vlm_model=settings.vlm_model,
    )


@app.post("/segment", response_model=SegmentationResponse)
async def segment_pdf(
    file: UploadFile = File(...),
    visualization: bool = Form(False),
    debug: bool = Form(False),
) -> SegmentationResponse:
    """Segment a coaching PDF into drill regions with extracted text.

    Args:
        file: PDF file upload.
        visualization: If true, include page and drill crop images in response.
        debug: If true, include debug info in response and save artifacts.

    Returns:
        SegmentationResponse with page segmentations and optional images.
    """
    # Validate file type
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted")

    # Read file
    pdf_bytes = await file.read()

    # Validate size
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    if len(pdf_bytes) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds {settings.max_upload_size_mb}MB limit",
        )

    # Validate PDF magic bytes
    if not pdf_bytes.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted")

    # Check VLM availability
    vlm_ok = await _vlm.check_health()
    if not vlm_ok:
        raise HTTPException(
            status_code=503,
            detail="VLM service unavailable. Check Ollama and model status.",
        )

    # Override debug setting if requested
    run_settings = Settings(
        **{
            **settings.model_dump(),
            "debug_mode": debug or settings.debug_mode,
        }
    )

    logger.info(f"Starting segmentation for '{file.filename}' ({len(pdf_bytes)} bytes)")

    try:
        response = await run_pipeline(
            pdf_bytes=pdf_bytes,
            filename=file.filename,
            vlm=_vlm,
            settings=run_settings,
            visualization=visualization,
        )
    except Exception as e:
        logger.error(f"Pipeline failed for '{file.filename}': {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="Segmentation failed",
        )

    total_drills = sum(len(p.drills) for p in response.pages)
    logger.info(
        f"Segmentation complete for '{file.filename}': "
        f"{len(response.pages)} pages, {total_drills} drills"
    )
    return response
