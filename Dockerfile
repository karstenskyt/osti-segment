ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}
ARG PLATFORM=windows

WORKDIR /app

# System dependencies (PyMuPDF is self-contained, no poppler/tesseract needed)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# DGX: Back up NVIDIA torch (PyPI ARM64 wheels are CPU-only)
RUN if [ "${PLATFORM}" = "dgx" ]; then \
        PYDIR=$(python -c "import site; print(site.getsitepackages()[0])") && \
        mkdir -p /tmp/nv_backup && \
        cp -a ${PYDIR}/torch /tmp/nv_backup/torch && \
        cp -a ${PYDIR}/torch-*.dist-info /tmp/nv_backup/ && \
        if [ -d "${PYDIR}/torchvision" ]; then \
            cp -a ${PYDIR}/torchvision /tmp/nv_backup/torchvision && \
            cp -a ${PYDIR}/torchvision-*.dist-info /tmp/nv_backup/; \
        fi; \
    fi

# Install Python dependencies
COPY requirements.txt requirements.windows.txt requirements.dgx.txt ./
RUN if [ "${PLATFORM}" = "windows" ]; then \
        pip install --no-cache-dir -r requirements.windows.txt; \
    elif [ "${PLATFORM}" = "dgx" ]; then \
        pip install --no-cache-dir -r requirements.dgx.txt; \
    else \
        pip install --no-cache-dir -r requirements.txt; \
    fi

# DGX: Restore NVIDIA torch
RUN if [ "${PLATFORM}" = "dgx" ]; then \
        PYDIR=$(python -c "import site; print(site.getsitepackages()[0])") && \
        rm -rf ${PYDIR}/torch ${PYDIR}/torch-*.dist-info && \
        rm -rf ${PYDIR}/torchvision ${PYDIR}/torchvision-*.dist-info && \
        cp -a /tmp/nv_backup/torch ${PYDIR}/torch && \
        cp -a /tmp/nv_backup/torch-*.dist-info ${PYDIR}/ && \
        if [ -d /tmp/nv_backup/torchvision ]; then \
            cp -a /tmp/nv_backup/torchvision ${PYDIR}/torchvision && \
            cp -a /tmp/nv_backup/torchvision-*.dist-info ${PYDIR}/; \
        fi && \
        rm -rf /tmp/nv_backup; \
    fi

# Copy application code
COPY osti_segment/ ./osti_segment/

# Create output directory for debug artifacts
RUN mkdir -p /app/output

# Expose FastAPI port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run with uvicorn
CMD ["python", "-m", "osti_segment"]
