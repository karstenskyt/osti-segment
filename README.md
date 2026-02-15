# OSTI Segment

PDF segmentation microservice for soccer coaching session plans. Extracts spatial regions, text with bounding boxes, and diagram images from uploaded PDFs using a vision-language model (VLM).

This is a **pre-semantic** service — it has no concept of coaching content structure (setup, sequence, coaching points). It produces raw spatial and text data that downstream services like [osti-parse](https://github.com/karstenskyt/osti-parse) consume.

## Architecture

Open [`architecture.html`](architecture.html) in a browser to explore the C4 architecture diagrams (System Context, Container, Pipeline Flow, and Deployment).

## Quick start

```bash
# 1. Clone and set up the virtual environment
python -m venv .venv
.venv\Scripts\pip install -e ".[dev]"                  # Windows
# .venv/bin/pip install -e ".[dev]"                     # Linux/macOS

# 2. Run with Docker Compose (requires an NVIDIA GPU)
cp .env.windows.example .env                            # or .env.dgx.example
docker compose -f docker-compose.yml -f docker-compose.windows.yml up -d

# 3. Test the service
curl -X POST http://localhost:8010/segment \
  -F "file=@session.pdf"
```

## API

### `POST /segment`

Upload a coaching PDF and receive spatial segmentation data.

| Parameter | Type | Description |
|-----------|------|-------------|
| `file` | PDF upload | Coaching session plan PDF (max 50 MB) |
| `visualization` | bool (form) | Include page/drill images in response |
| `debug` | bool (form) | Include debug info in response |

Returns `SegmentationResponse` with per-page drill regions, bounding boxes, extracted text, positioned text lines, and optional images.

### `GET /health`

Returns service status and VLM availability.

## Pipeline stages

1. **PDF Processing** — Render pages at 300 DPI via PyMuPDF, extract text blocks with bounding boxes
2. **Drill Segmentation** — VLM identifies drill regions per page (fallback: image-based heuristic)
3. **Text Extraction** — Native PDF text + text box detection via image processing, then per-box VLM OCR
4. **Diagram Cropping** — Isolate drill diagram images

## Testing

```bash
.venv\Scripts\python -m pytest tests/ -v               # Windows
# .venv/bin/python -m pytest tests/ -v                   # Linux/macOS
```

## Configuration

All settings are configurable via environment variables (see `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_URL` | `http://ollama:11434` | Ollama API endpoint |
| `VLM_MODEL` | `qwen3-vl:8b` | Vision-language model |
| `VLM_TIMEOUT_SECONDS` | `600` | VLM request timeout |
| `VLM_MAX_TOKENS_SEGMENTATION` | `4096` | Max tokens for page segmentation VLM calls |
| `VLM_MAX_TOKENS_TEXT_EXTRACTION` | `2048` | Max tokens for diagram OCR VLM calls |
| `RENDER_DPI` | `300` | PDF page render resolution |
| `MAX_UPLOAD_SIZE_MB` | `50` | Upload size limit |
| `DEBUG_MODE` | `false` | Save debug artifacts to `output/` |

## Deployment targets

| Platform | Compose override | Base image | Model |
|----------|------------------|------------|-------|
| Windows (RTX 5070 Ti) | `docker-compose.windows.yml` | `python:3.12-slim` | `qwen3-vl:8b` |
| DGX Spark (Blackwell) | `docker-compose.dgx.yml` | `nvcr.io/nvidia/pytorch:25.11-py3` | `qwen3-vl:32b` |
