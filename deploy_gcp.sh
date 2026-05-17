#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# deploy_gcp.sh — Build, push, and deploy to GCP Cloud Run (free tier)
#
# Prerequisites:
#   1. gcloud CLI installed and authenticated: gcloud auth login
#   2. Docker installed and running
#   3. Your trained model is in ./best_model/
#
# Free-tier limits that apply:
#   - Cloud Run: 2M requests/month, 360,000 GB-seconds/month, 180,000 vCPU-seconds/month
#   - Artifact Registry: 0.5 GB free storage per region per month
#   - Egress: first 1 GB free per month
#
# This script stays within free tier by:
#   - Using --min-instances 0 (scale-to-zero, no idle charges)
#   - 512 MB memory (sufficient for DistilBERT CPU inference)
#   - 1 vCPU
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

# ── CONFIG — edit these ───────────────────────────────────────────────────────
PROJECT_ID="your-gcp-project-id"           # ← replace
REGION="us-central1"                        # free-tier eligible region
REPO_NAME="agnews-repo"                     # Artifact Registry repo name
IMAGE_NAME="agnews-classifier"
SERVICE_NAME="agnews-classifier"
TAG="latest"

# Derived
AR_HOST="${REGION}-docker.pkg.dev"
IMAGE_URI="${AR_HOST}/${PROJECT_ID}/${REPO_NAME}/${IMAGE_NAME}:${TAG}"

echo "──────────────────────────────────────────────"
echo "  Project  : ${PROJECT_ID}"
echo "  Region   : ${REGION}"
echo "  Image    : ${IMAGE_URI}"
echo "  Service  : ${SERVICE_NAME}"
echo "──────────────────────────────────────────────"

# ── Step 1: Enable required GCP APIs ─────────────────────────────────────────
echo "[1/5] Enabling GCP APIs …"
gcloud services enable \
    run.googleapis.com \
    artifactregistry.googleapis.com \
    cloudbuild.googleapis.com \
    --project="${PROJECT_ID}"

# ── Step 2: Create Artifact Registry repository (idempotent) ──────────────────
echo "[2/5] Creating Artifact Registry repository …"
gcloud artifacts repositories create "${REPO_NAME}" \
    --repository-format=docker \
    --location="${REGION}" \
    --description="AG News classifier images" \
    --project="${PROJECT_ID}" \
    2>/dev/null || echo "  Repository already exists — skipping."

# ── Step 3: Authenticate Docker to Artifact Registry ─────────────────────────
echo "[3/5] Authenticating Docker …"
gcloud auth configure-docker "${AR_HOST}" --quiet

# ── Step 4: Build and push the Docker image ───────────────────────────────────
echo "[4/5] Building Docker image (this takes ~5–10 min first time) …"
docker build \
    --platform linux/amd64 \
    -t "${IMAGE_NAME}:${TAG}" \
    -t "${IMAGE_URI}" \
    .

echo "  Pushing image to Artifact Registry …"
docker push "${IMAGE_URI}"

# ── Step 5: Deploy to Cloud Run ───────────────────────────────────────────────
echo "[5/5] Deploying to Cloud Run …"
gcloud run deploy "${SERVICE_NAME}" \
    --image="${IMAGE_URI}" \
    --platform=managed \
    --region="${REGION}" \
    --project="${PROJECT_ID}" \
    --allow-unauthenticated \
    --memory=512Mi \
    --cpu=1 \
    --concurrency=80 \
    --min-instances=0 \
    --max-instances=3 \
    --timeout=300 \
    --set-env-vars="MODEL_DIR=/app/best_model" \
    --port=8080

# ── Print live URL ─────────────────────────────────────────────────────────────
SERVICE_URL=$(gcloud run services describe "${SERVICE_NAME}" \
    --platform=managed \
    --region="${REGION}" \
    --project="${PROJECT_ID}" \
    --format="value(status.url)")

echo ""
echo "╔══════════════════════════════════════════════════╗"
echo "  ✅  Deployment complete!"
echo "  Service URL : ${SERVICE_URL}"
echo "  Health check: ${SERVICE_URL}/health"
echo "  Predict     : ${SERVICE_URL}/predict"
echo "  API Docs    : ${SERVICE_URL}/docs"
echo "╚══════════════════════════════════════════════════╝"

# ── Quick smoke test ───────────────────────────────────────────────────────────
echo "Running smoke test …"
curl -s -X POST "${SERVICE_URL}/predict" \
    -H "Content-Type: application/json" \
    -d '{"text": "NASA announces new Mars mission with next-generation rover."}' \
    | python3 -m json.tool

# ─────────────────────────────────────────────────────────────────────────────
# COST GUARD — monitoring commands:
#
# View logs:
#   gcloud run services logs read agnews-classifier --region=us-central1
#
# View metrics (requests, latency):
#   gcloud monitoring dashboards list
#
# Delete service (to avoid any charges):
#   gcloud run services delete agnews-classifier --region=us-central1
#
# Free tier summary (as of 2024):
#   Cloud Run  → 2M requests/mo free, 360k GB-s/mo free
#   AR storage → 0.5 GB/region free (our image ~1.4 GB → ~$0.14/mo after free)
#   To stay fully free: delete image after demo, or use Cloud Build triggers
#                       only for active interview/demo periods.
# ─────────────────────────────────────────────────────────────────────────────
