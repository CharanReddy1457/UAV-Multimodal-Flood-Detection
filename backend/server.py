import base64
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .model_service import (
    analyze_flood_image,
    get_perception_evidence,
    build_api_evidence_images,
)

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"

app = FastAPI(title="FloodLens - UAV Flood Scene Analysis")
app.mount("/static", StaticFiles(directory=str(FRONTEND)), name="static")


@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "service": "FloodLens", "models": "loaded"}


def array_to_data_url(arr):
    if arr is None:
        return None
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    if not ok:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")


@app.post("/analyze")
async def analyze(image: UploadFile = File(...), question: str = Form(...)):
    suffix = Path(image.filename or "").suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise HTTPException(400, "Please upload JPG, JPEG, PNG, or WEBP.")
    if not question.strip():
        raise HTTPException(400, "Question is required.")

    content = await image.read()
    if len(content) > 15 * 1024 * 1024:
        raise HTTPException(413, "Image is too large. Maximum is 15 MB.")

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
            f.write(content)
            temp_path = f.name

        # Use the real user's trained inference router.
        result = analyze_flood_image(temp_path, question)

        # The router's simple count/presence/severity paths don't return
        # full visual evidence, so compute it once for the UI.
        evidence = result.get("evidence")
        if not evidence or "water_mask" not in evidence:
            evidence = get_perception_evidence(temp_path, "What is the flood severity?")

        visuals = build_api_evidence_images(temp_path, evidence)

        return {
            "status": "ok",
            "filename": image.filename,
            "question": question,
            "answer": result.get("answer", "No answer"),
            "confidence": (
                float(result["confidence"]) * 100
                if "confidence" in result else
                float(evidence.get("vqa_confidence", 0)) * 100
            ),
            "route": result.get("route", "—"),
            "question_type": result.get("question_type", "—"),
            "metrics": {
                "water_coverage": evidence.get("water_coverage_percent"),
                "water_attention": evidence.get("water_attention_percent"),
                "houses": evidence.get("houses_detected"),
                "roads": evidence.get("roads_detected"),
                "vehicles": evidence.get("vehicles_detected"),
            },
            "evidence": {
                "original": array_to_data_url(visuals["original"]),
                "water_mask": array_to_data_url(visuals["water_mask"]),
                "yolo": array_to_data_url(visuals["yolo"]),
                "gradcam": array_to_data_url(visuals["gradcam"]),
                "attention": array_to_data_url(visuals["attention"]),
            },
            "explanation": (
                result.get("answer")
                if result.get("question_type") == "relation"
                else None
            ),
        }

    except Exception as exc:
        raise HTTPException(
            500,
            f"Analysis failed: {type(exc).__name__}: {exc}"
        ) from exc
    finally:
        if temp_path:
            try:
                os.remove(temp_path)
            except OSError:
                pass
