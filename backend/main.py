"""
PoseTrust — FastAPI Backend Entry Point
Serves:
  - REST API (/api/*)
  - Generated forensic artifacts (/artifacts/*)
  - Uploaded evidence media (/uploads/*)
  - Separated Frontend static web app (/) when running locally or via ngrok
"""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from core.deepfake_model import MODEL_PATH
from db.database import init_db
from routes import analyze, evidence, history, reports

BASE_DIR = Path(__file__).resolve().parent
STORAGE_DIR = BASE_DIR / "storage"
UPLOADS_DIR = STORAGE_DIR / "uploads"
ARTIFACTS_DIR = STORAGE_DIR / "artifacts"
FRONTEND_DIR = BASE_DIR.parent / "frontend"

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="PoseTrust Forensic API",
    description="Explainable Audio-Visual & Whole-Body Pose Deepfake Detection API",
    version="2.0.0",
    lifespan=lifespan,
)

# Allow Vercel frontend & local dev origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    from fastapi.responses import Response
    return Response(status_code=204)


@app.get("/api/health")
def health_check():
    return {
        "status": "online",
        "version": "2.0.0",
        "model_loaded": MODEL_PATH.exists(),
        "model_path": MODEL_PATH.name,
    }


app.include_router(evidence.router)
app.include_router(analyze.router)
app.include_router(history.router)
app.include_router(reports.router)

app.mount("/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")
app.mount("/artifacts", StaticFiles(directory=str(ARTIFACTS_DIR)), name="artifacts")

# Serve frontend locally on "/" so 1 command + 1 ngrok tunnel serves the whole app
if FRONTEND_DIR.exists() and os.environ.get("POSETRUST_API_ONLY", "0") != "1":
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
