# OSTI Segment — Project Instructions

## Testing

Run tests using the project virtual environment:

```bash
# Windows
.venv\Scripts\python -m pytest tests/ -v

# Linux / macOS
.venv/bin/python -m pytest tests/ -v
```

A root `conftest.py` guard will abort with a clear error if the wrong
interpreter is used, but prefer getting it right in the first place.

## Virtual Environment

```bash
python -m venv .venv
.venv\Scripts\pip install -e ".[dev]"   # Windows
.venv/bin/pip install -e ".[dev]"       # Linux / macOS
```

## Deployment Profiles

Two platform profiles with Docker Compose overrides:

| Platform | Compose override | Base image | VLM model |
|----------|------------------|------------|-----------|
| Windows (RTX 5070 Ti) | `docker-compose.windows.yml` | `python:3.12-slim` | `qwen3-vl:8b` |
| DGX Spark (Blackwell) | `docker-compose.dgx.yml` | `nvcr.io/nvidia/pytorch:25.11-py3` | `qwen3-vl:32b` |

```bash
# Windows
cp .env.windows.example .env
docker compose -f docker-compose.yml -f docker-compose.windows.yml up -d

# DGX
cp .env.dgx.example .env
docker compose -f docker-compose.yml -f docker-compose.dgx.yml up -d
```

All settings are configurable via environment variables (see `.env.example`).

## Architecture

This is a focused microservice for PDF segmentation only:

- `osti_segment/pipeline/` — Pipeline stages (orchestrator, pdf_processor, segmenter, text_extractor, textbox_detector, diagram_cropper)
- `osti_segment/vlm/` — VLM backend abstraction and prompt templates
- `osti_segment/models/` — Internal data models and API response models
- `osti_segment/debug/` — Debug artifact saving
- `osti_segment/main.py` — FastAPI app (POST /segment, GET /health)
- `osti_segment/config.py` — Settings via pydantic-settings

## Key Design Decisions

- **No OSTI dependency** — this service is pre-semantic. It extracts spatial regions, text, and images. It has no concept of "setup vs sequence."
- **SegmentationResponse** is defined locally — not in the osti package.
- **All coordinates in page-pixel space** at render_dpi. Not normalized 0-100.
- **text_lines always populated** — positioned but unclassified lines are always returned, enabling downstream services (osti-parse) to produce source-coordinate traceability.

## Code Style

- Internal models use dataclasses (`osti_segment/models/internal.py`)
- API models use Pydantic (`osti_segment/models/response.py`)
- VLM backend accepts `image_data: bytes` (not file paths)
- All coordinates in pixel space (not normalized 0-100)
