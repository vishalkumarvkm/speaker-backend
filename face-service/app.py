import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from insightface.app import FaceAnalysis

DATA_DIR = Path(os.getenv("FACE_DATA_DIR", "/app/data"))
DATA_FILE = DATA_DIR / "faces.json"
MODEL_NAME = os.getenv("INSIGHTFACE_MODEL", "buffalo_sc")
MATCH_THRESHOLD = float(os.getenv("FACE_MATCH_THRESHOLD", "0.42"))
MAX_SAMPLES_PER_PERSON = int(os.getenv("MAX_SAMPLES_PER_PERSON", "5"))

app = FastAPI(title="Pravakta Face Recognition Service")

_db_lock = threading.Lock()
_infer_lock = threading.Lock()
_face_app: FaceAnalysis | None = None


def _get_face_app() -> FaceAnalysis:
    global _face_app
    if _face_app is None:
        fa = FaceAnalysis(name=MODEL_NAME, providers=["CPUExecutionProvider"])
        fa.prepare(ctx_id=-1, det_size=(640, 640))
        _face_app = fa
    return _face_app


def _load_db() -> dict[str, Any]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not DATA_FILE.exists():
        return {"people": {}}
    try:
        with DATA_FILE.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("people"), dict):
            return data
    except Exception:
        pass
    return {"people": {}}


def _save_db(data: dict[str, Any]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = DATA_FILE.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    tmp_path.replace(DATA_FILE)


def _decode_image(raw_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image bytes")
    return img


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-8:
        return vec
    return vec / norm


@app.on_event("startup")
def startup_event() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    _get_face_app()


@app.get("/health")
def health() -> dict[str, Any]:
    with _db_lock:
        db = _load_db()
        names = list(db["people"].keys())
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "people_count": len(names),
        "names": names,
    }


@app.get("/faces")
def list_faces() -> dict[str, Any]:
    with _db_lock:
        db = _load_db()
        people = [
            {
                "name": name,
                "samples": len(info.get("embeddings", [])),
                "updated_at": info.get("updated_at"),
            }
            for name, info in db["people"].items()
        ]
    return {"people": people}


@app.post("/enroll")
async def enroll_face(
    name: str = Form(...),
    file: UploadFile = File(...),
) -> dict[str, Any]:
    clean_name = " ".join(name.strip().split())
    if not clean_name:
        raise HTTPException(status_code=400, detail="Name cannot be empty")

    raw_bytes = await file.read()
    img = _decode_image(raw_bytes)

    with _infer_lock:
        faces = _get_face_app().get(img)

    if not faces:
        return {"status": "no_face", "message": "No face detected in the current camera frame."}

    # Pick the largest/closest face in the frame
    primary_face = max(
        faces,
        key=lambda f: float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])),
    )
    emb = _normalize(np.asarray(primary_face.embedding, dtype=np.float32)).tolist()

    now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with _db_lock:
        db = _load_db()
        # Match existing name case-insensitively if already present
        existing_key = next(
            (k for k in db["people"].keys() if k.lower() == clean_name.lower()),
            clean_name,
        )
        entry = db["people"].get(
            existing_key,
            {"embeddings": [], "created_at": now_iso, "updated_at": now_iso},
        )
        embeddings = entry.get("embeddings", [])
        embeddings.append(emb)
        if len(embeddings) > MAX_SAMPLES_PER_PERSON:
            embeddings = embeddings[-MAX_SAMPLES_PER_PERSON:]
        entry["embeddings"] = embeddings
        entry["updated_at"] = now_iso
        db["people"][existing_key] = entry
        _save_db(db)
        sample_count = len(embeddings)

    return {
        "status": "enrolled",
        "name": existing_key,
        "samples": sample_count,
    }


@app.post("/recognize")
async def recognize_faces(file: UploadFile = File(...)) -> dict[str, Any]:
    raw_bytes = await file.read()
    img = _decode_image(raw_bytes)

    with _infer_lock:
        faces = _get_face_app().get(img)

    if not faces:
        return {"faces": [], "known_names": [], "unknown_count": 0}

    with _db_lock:
        db = _load_db()
        gallery: list[tuple[str, np.ndarray]] = []
        for person_name, info in db["people"].items():
            for raw_emb in info.get("embeddings", []):
                gallery.append((person_name, np.asarray(raw_emb, dtype=np.float32)))

    results: list[dict[str, Any]] = []
    known_names: list[str] = []
    unknown_count = 0

    for face in faces:
        query_emb = _normalize(np.asarray(face.embedding, dtype=np.float32))
        best_name = None
        best_score = -1.0

        for person_name, saved_emb in gallery:
            score = float(np.dot(query_emb, saved_emb))
            if score > best_score:
                best_score = score
                best_name = person_name

        if best_name is not None and best_score >= MATCH_THRESHOLD:
            results.append(
                {
                    "name": best_name,
                    "confidence": round(best_score, 3),
                    "known": True,
                }
            )
            if best_name not in known_names:
                known_names.append(best_name)
        else:
            unknown_count += 1
            results.append(
                {
                    "name": None,
                    "confidence": round(max(best_score, 0.0), 3),
                    "known": False,
                }
            )

    return {
        "faces": results,
        "known_names": known_names,
        "unknown_count": unknown_count,
    }


@app.delete("/faces/{name}")
def delete_face(name: str) -> dict[str, Any]:
    target = name.strip().lower()
    with _db_lock:
        db = _load_db()
        matched_key = next(
            (k for k in db["people"].keys() if k.lower() == target),
            None,
        )
        if not matched_key:
            return {"status": "not_found", "name": name}
        del db["people"][matched_key]
        _save_db(db)
    return {"status": "deleted", "name": matched_key}
