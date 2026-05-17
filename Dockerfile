# ─────────────────────────────────────────────────────────────────────────────
# Multi-stage Dockerfile for AG News FastAPI inference service
#
# Build:
#   docker build -t agnews-classifier:latest .
#
# Run locally (mount your best_model dir):
#   docker run -p 8080:8080 \
#       -v "$(pwd)/best_model:/app/best_model" \
#       -e MODEL_DIR=/app/best_model \
#       agnews-classifier:latest
#
# Target image size: ~1.4 GB (CPU-only torch + transformers)
# ─────────────────────────────────────────────────────────────────────────────

# ── Stage 1: builder — install deps into a venv ───────────────────────────────
FROM python:3.10-slim AS builder

WORKDIR /install

# System deps needed to compile some wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Create an isolated venv
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install CPU-only PyTorch first (saves ~800 MB vs CUDA wheel)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
        torch==2.2.2 \
        --index-url https://download.pytorch.org/whl/cpu

# Install remaining serving dependencies
COPY requirements_serve.txt .
RUN grep -v "^torch" requirements_serve.txt | grep -v "^#" | grep -v "^$" \
    > requirements_serve_notorch.txt && \
    pip install --no-cache-dir -r requirements_serve_notorch.txt


# ── Stage 2: runtime — lean image ─────────────────────────────────────────────
FROM python:3.10-slim AS runtime

WORKDIR /app

# Copy only the venv from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy application code
COPY app/ ./app/

# The trained model is baked in at build time OR mounted at runtime.
# To bake in (recommended for Cloud Run):
#   Add: COPY best_model/ ./best_model/
# To mount at runtime, set -v and MODEL_DIR env var instead.
# For CI/CD + Cloud Run we recommend COPY:
COPY best_model/ ./best_model/

# Runtime environment
ENV MODEL_DIR=/app/best_model \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Cloud Run injects PORT; default to 8080
ENV PORT=8080
EXPOSE 8080

# Non-root user for security
RUN adduser --disabled-password --gecos "" appuser && \
    chown -R appuser:appuser /app
USER appuser

# Healthcheck (Cloud Run also has its own probe via /health)
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/health')"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", \
     "--workers", "1", "--timeout-keep-alive", "65"]
