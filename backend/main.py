import json
import os
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import ultralytics
from dotenv import load_dotenv
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response

from database import (
    clear_sessions,
    compute_analytics,
    delete_session,
    generate_csv_report,
    get_session,
    init_db,
    list_sessions,
    save_session,
)
from schemas import FrameDetectRequest, SettingsUpdateRequest
from tracker import (
    ALLOWED_MODELS,
    ALLOWED_TRACKERS,
    TrackingSessionState,
    decode_base64_frame,
    decode_image_bytes,
)
from video_processor import UPLOADS_DIR, VideoJobManager

load_dotenv()

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov"}
MAX_VIDEO_BYTES = 500 * 1024 * 1024  # 500 MB safety cap

runtime_settings = {
    "confidence_threshold": float(os.getenv("YOLO_CONFIDENCE", "0.35")),
    "yolo_model": os.getenv("YOLO_DEFAULT_MODEL", "yolo11n.pt"),
    "tracker_algorithm": "bytetrack"
    if "bytetrack" in os.getenv("YOLO_DEFAULT_TRACKER", "botsort").lower()
    else "botsort",
    "detection_fps": 12,
}

live_sessions: Dict[str, TrackingSessionState] = {}
video_jobs = VideoJobManager()


def _detect_compute_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return f"CUDA ({torch.cuda.get_device_name(0)})"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "Apple MPS"
    except Exception:
        pass
    return "CPU"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield
    live_sessions.clear()


app = FastAPI(
    title="AI Object Detection & Real-Time Tracking API",
    description="FastAPI computer vision backend powered by Ultralytics YOLOv8, OpenCV, and ByteTrack / BoT-SORT.",
    version="1.0.0",
    lifespan=lifespan,
)

cors_origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000,*"
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins if "*" not in cors_origins else ["*"],
    allow_credentials=False if "*" in cors_origins else True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _parse_optional_json(raw: Optional[str]) -> Optional[Dict[str, Any]]:
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


async def _handle_multipart_detect(
    file: UploadFile,
    session_id: Optional[str],
    model: Optional[str],
    tracker: Optional[str],
    confidence: Optional[float],
    source_name: str,
    counting_line_json: Optional[str] = None,
    speed_calibration_json: Optional[str] = None,
    alert_settings_json: Optional[str] = None,
):
    model_name = model or runtime_settings["yolo_model"]
    tracker_name = tracker or runtime_settings["tracker_algorithm"]
    conf = (
        float(confidence)
        if confidence is not None
        else float(runtime_settings["confidence_threshold"])
    )

    if model_name not in ALLOWED_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported YOLO model '{model_name}'. Allowed: {sorted(ALLOWED_MODELS)}",
        )
    if tracker_name not in ALLOWED_TRACKERS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported tracker algorithm. Use 'botsort' or 'bytetrack'.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty frame payload received.")

    try:
        frame = decode_image_bytes(raw_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to decode JPEG frame: {exc}")

    counting_line = _parse_optional_json(counting_line_json)
    speed_calibration = _parse_optional_json(speed_calibration_json)
    alert_settings = _parse_optional_json(alert_settings_json)

    sid = session_id or str(uuid.uuid4())
    session = live_sessions.get(sid)
    if (
        session is None
        or session.model_name != model_name
        or session.tracker_name != tracker_name
    ):
        # Evict oldest unfinalized live sessions to prevent unbounded model/VRAM growth
        while len(live_sessions) >= 12 and sid not in live_sessions:
            oldest_sid = next(iter(live_sessions))
            live_sessions.pop(oldest_sid, None)
        try:
            session = TrackingSessionState(
                session_id=sid,
                source_type="webcam",
                source_name=source_name,
                model_name=model_name,
                tracker_name=tracker_name,
                confidence=conf,
                counting_line=counting_line,
                speed_calibration=speed_calibration,
                alert_settings=alert_settings,
            )
            live_sessions[sid] = session
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to load pretrained YOLO model '{model_name}': {exc}",
            )

    try:
        response, _ = session.process_frame(
            frame,
            confidence_override=conf,
            counting_line=counting_line,
            speed_calibration=speed_calibration,
            alert_settings=alert_settings,
        )
        return response
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"YOLO inference / {tracker_name} tracking error: {exc}",
        )


@app.post("/detect")
async def detect_multipart_root(
    file: UploadFile = File(...),
    session_id: Optional[str] = Form(default=None),
    model: Optional[str] = Form(default=None),
    tracker: Optional[str] = Form(default=None),
    confidence: Optional[float] = Form(default=None),
    source_name: str = Form(default="Live Webcam Stream"),
    counting_line_json: Optional[str] = Form(default=None),
    speed_calibration_json: Optional[str] = Form(default=None),
    alert_settings_json: Optional[str] = Form(default=None),
):
    return await _handle_multipart_detect(
        file=file,
        session_id=session_id,
        model=model,
        tracker=tracker,
        confidence=confidence,
        source_name=source_name,
        counting_line_json=counting_line_json,
        speed_calibration_json=speed_calibration_json,
        alert_settings_json=alert_settings_json,
    )


@app.post("/api/detect")
async def detect_multipart_api(
    file: UploadFile = File(...),
    session_id: Optional[str] = Form(default=None),
    model: Optional[str] = Form(default=None),
    tracker: Optional[str] = Form(default=None),
    confidence: Optional[float] = Form(default=None),
    source_name: str = Form(default="Live Webcam Stream"),
    counting_line_json: Optional[str] = Form(default=None),
    speed_calibration_json: Optional[str] = Form(default=None),
    alert_settings_json: Optional[str] = Form(default=None),
):
    return await _handle_multipart_detect(
        file=file,
        session_id=session_id,
        model=model,
        tracker=tracker,
        confidence=confidence,
        source_name=source_name,
        counting_line_json=counting_line_json,
        speed_calibration_json=speed_calibration_json,
        alert_settings_json=alert_settings_json,
    )


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": runtime_settings["yolo_model"],
        "tracker_active": runtime_settings["tracker_algorithm"],
        "device": _detect_compute_device(),
        "opencv_version": cv2.__version__,
        "ultralytics_version": getattr(ultralytics, "__version__", "8.x"),
    }


@app.get("/api/settings")
def get_settings():
    return runtime_settings


@app.put("/api/settings")
def update_settings(payload: SettingsUpdateRequest):
    if payload.yolo_model not in ALLOWED_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported YOLO model. Choose from: {sorted(ALLOWED_MODELS)}",
        )
    if payload.tracker_algorithm not in ALLOWED_TRACKERS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported tracker. Choose 'bytetrack' or 'botsort'.",
        )
    runtime_settings["confidence_threshold"] = payload.confidence_threshold
    runtime_settings["yolo_model"] = payload.yolo_model
    runtime_settings["tracker_algorithm"] = payload.tracker_algorithm
    runtime_settings["detection_fps"] = payload.detection_fps
    return runtime_settings


@app.post("/api/detect/frame")
def detect_frame(payload: FrameDetectRequest):
    model_name = payload.model or runtime_settings["yolo_model"]
    tracker_name = payload.tracker or runtime_settings["tracker_algorithm"]
    conf = (
        payload.confidence
        if payload.confidence is not None
        else runtime_settings["confidence_threshold"]
    )

    if model_name not in ALLOWED_MODELS:
        raise HTTPException(status_code=400, detail="Unsupported YOLO model name.")
    if tracker_name not in ALLOWED_TRACKERS:
        raise HTTPException(status_code=400, detail="Unsupported tracker algorithm.")

    try:
        frame = decode_base64_frame(payload.image_base64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid frame image: {exc}")

    sid = payload.session_id or str(uuid.uuid4())
    session = live_sessions.get(sid)
    if session is None:
        session = TrackingSessionState(
            session_id=sid,
            source_type="webcam",
            source_name=payload.source_name,
            model_name=model_name,
            tracker_name=tracker_name,
            confidence=conf,
        )
        live_sessions[sid] = session

    response, _ = session.process_frame(frame, confidence_override=conf)
    return response


@app.post("/api/sessions/{session_id}/finalize")
def finalize_live_session(session_id: str):
    session = live_sessions.pop(session_id, None)
    if session is None:
        existing = get_session(session_id)
        if existing:
            return existing
        raise HTTPException(status_code=404, detail="Active session not found.")

    record = session.to_session_record(download_url=None)
    if record["total_frames"] > 0:
        save_session(record)
    return record


@app.websocket("/ws/detect")
async def websocket_detect(websocket: WebSocket):
    await websocket.accept()
    session: Optional[TrackingSessionState] = None

    try:
        while True:
            message = await websocket.receive_json()
            msg_type = message.get("type")

            if msg_type == "config":
                model_name = str(message.get("model") or runtime_settings["yolo_model"])
                tracker_name = str(
                    message.get("tracker") or runtime_settings["tracker_algorithm"]
                )
                conf = float(
                    message.get("confidence", runtime_settings["confidence_threshold"])
                )
                source_name = str(message.get("source_name") or "Live Webcam Stream")

                session = TrackingSessionState(
                    source_type="webcam",
                    source_name=source_name,
                    model_name=model_name,
                    tracker_name=tracker_name,
                    confidence=conf,
                )
                live_sessions[session.session_id] = session
                await websocket.send_json(
                    {
                        "type": "session_started",
                        "session_id": session.session_id,
                    }
                )

            elif msg_type == "frame":
                if session is None:
                    session = TrackingSessionState(
                        source_type="webcam",
                        source_name="Live Webcam Stream",
                        model_name=runtime_settings["yolo_model"],
                        tracker_name=runtime_settings["tracker_algorithm"],
                        confidence=runtime_settings["confidence_threshold"],
                    )
                    live_sessions[session.session_id] = session

                image_b64 = message.get("image_base64", "")
                if not image_b64:
                    continue
                conf_override = message.get("confidence")

                try:
                    frame = decode_base64_frame(image_b64)
                    response, _ = session.process_frame(
                        frame,
                        confidence_override=float(conf_override)
                        if conf_override is not None
                        else None,
                    )
                    await websocket.send_json(
                        {"type": "detection", "data": response}
                    )
                except Exception as exc:
                    await websocket.send_json({"type": "error", "detail": str(exc)})

            elif msg_type == "finalize":
                if session is not None:
                    live_sessions.pop(session.session_id, None)
                    record = session.to_session_record(download_url=None)
                    if record["total_frames"] > 0:
                        save_session(record)
                    await websocket.send_json(
                        {"type": "session_saved", "session_id": record["id"]}
                    )
                    session = None

    except WebSocketDisconnect:
        if session is not None:
            live_sessions.pop(session.session_id, None)
            record = session.to_session_record(download_url=None)
            if record["total_frames"] > 0:
                save_session(record)


@app.post("/api/video/upload")
async def upload_video(
    file: UploadFile = File(...),
    model: str = Form(default="yolo11n.pt"),
    tracker: str = Form(default="botsort"),
    confidence: float = Form(default=0.35),
    counting_line_json: Optional[str] = Form(default=None),
    speed_calibration_json: Optional[str] = Form(default=None),
    alert_settings_json: Optional[str] = Form(default=None),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing video filename.")

    safe_name = Path(file.filename).name
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format. Allowed extensions: .mp4, .avi, .mov",
        )

    if model not in ALLOWED_MODELS:
        raise HTTPException(status_code=400, detail="Unsupported YOLO model selection.")
    if tracker not in ALLOWED_TRACKERS:
        raise HTTPException(status_code=400, detail="Unsupported tracking algorithm.")

    temp_path = UPLOADS_DIR / f"{uuid.uuid4()}{ext}"
    bytes_written = 0
    try:
        with temp_path.open("wb") as out_f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                bytes_written += len(chunk)
                if bytes_written > MAX_VIDEO_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="Uploaded video exceeds 500 MB size limit.",
                    )
                out_f.write(chunk)
    except HTTPException:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Failed to store upload: {exc}")

    return video_jobs.start_job(
        input_path=temp_path,
        original_filename=safe_name,
        model_name=model,
        tracker_name=tracker,
        confidence=float(confidence),
        counting_line=_parse_optional_json(counting_line_json),
        speed_calibration=_parse_optional_json(speed_calibration_json),
        alert_settings=_parse_optional_json(alert_settings_json),
    )


@app.get("/api/video/status/{job_id}")
def get_video_status(job_id: str):
    if not re.fullmatch(r"[0-9a-fA-F\-]{36}", job_id):
        raise HTTPException(status_code=400, detail="Invalid job identifier.")
    job = video_jobs.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Video processing job not found.")
    return job


@app.get("/api/video/download/{job_id}")
def download_processed_video(job_id: str):
    if not re.fullmatch(r"[0-9a-fA-F\-]{36}", job_id):
        raise HTTPException(status_code=400, detail="Invalid job identifier.")
    output_path = video_jobs.get_output_path(job_id)
    if output_path is None:
        raise HTTPException(status_code=404, detail="Processed video not available.")
    return FileResponse(
        path=str(output_path),
        media_type="video/mp4",
        filename=f"tracked_{job_id[:8]}.mp4",
    )


@app.get("/api/analytics")
def get_analytics(
    session_id: Optional[str] = Query(default=None),
    period: str = Query(default="all"),
):
    safe_period = period if period in {"all", "daily", "weekly"} else "all"
    return compute_analytics(session_id=session_id, period=safe_period)


@app.get("/api/reports/csv")
def export_csv_report(
    session_id: Optional[str] = Query(default=None),
    period: str = Query(default="all"),
):
    safe_period = period if period in {"all", "daily", "weekly"} else "all"
    csv_body = generate_csv_report(session_id=session_id, period=safe_period)
    return Response(
        content=csv_body,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="visionlab_{safe_period}_report.csv"'
        },
    )


@app.get("/api/sessions")
def get_sessions_list():
    return list_sessions()


@app.get("/api/sessions/{session_id}")
def get_session_detail(session_id: str):
    session = get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Detection session not found.")
    return session


@app.delete("/api/sessions/{session_id}")
def delete_session_endpoint(session_id: str):
    deleted = delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Detection session not found.")
    return {"deleted": True, "session_id": session_id}


@app.delete("/api/sessions")
def clear_sessions_endpoint():
    clear_sessions()
    return {"cleared": True}
